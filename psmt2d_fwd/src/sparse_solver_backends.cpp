// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Pluggable complex-symmetric sparse direct solver backends:
//   - Intel MKL PARDISO (optional, mtype = 6 complex symmetric LDL^T)
//   - MUMPS ZMUMPS (optional, SYM = 2 complex symmetric LDL^T with METIS)
//   - SuiteSparse UMFPACK (optional, complex LU with shared symbolic analysis)
//   - Eigen::SparseLU (always available header-only fallback)

#include "psmt2d/sparse_solver.hpp"

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#ifdef PSMT2D_HAS_PARDISO
#include "psmt2d/pardiso_handle.hpp"
#endif

#ifdef PSMT2D_HAS_UMFPACK
#include <umfpack.h>
#endif

#ifdef PSMT2D_HAS_MUMPS
#include <zmumps_c.h>
#endif

namespace psmt2d {

namespace {

double clock_now_s() {
  return std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// 1. Intel MKL PARDISO backend (complex symmetric, mtype = 6)
// ============================================================================
#ifdef PSMT2D_HAS_PARDISO
class PardisoBackend final : public ISparseSolverBackend {
 public:
  PardisoBackend(int iparm1, int iparm7, int iparm20)
      : opt_iparm1_(iparm1), opt_iparm7_(iparm7), opt_iparm20_(iparm20) {}

  ~PardisoBackend() override { release(); }

  const char* name() const override { return "pardiso"; }
  bool supports_concurrent_slots() const override { return true; }

  void set_pattern(int n, const std::vector<int>& row_ptr0,
                   const std::vector<int>& col_idx0) override {
    release();
    n_ = n;
    nnz_u_ = static_cast<int>(col_idx0.size());
    ia_.resize(row_ptr0.size());
    for (size_t i = 0; i < row_ptr0.size(); ++i) ia_[i] = row_ptr0[i] + 1;
    ja_.resize(col_idx0.size());
    for (size_t i = 0; i < col_idx0.size(); ++i) ja_[i] = col_idx0[i] + 1;
  }

  void configure(int nfreq, bool keep_factors, int nworkers) override {
    const int want_nslots = (nworkers > 1 && nfreq > 1) ? std::min(nfreq, nworkers) : 1;
    bool layout_matches = (nslots_active_ == want_nslots) &&
                          (static_cast<int>(slots_.size()) == want_nslots);
    if (layout_matches) {
      for (int s = 0; s < want_nslots; ++s) {
        const int need_maxfct = keep_factors ? ((nfreq - 1 - s) / want_nslots + 1) : 1;
        if (slots_[static_cast<size_t>(s)].maxfct < need_maxfct) {
          layout_matches = false;
          break;
        }
      }
    }
    if (layout_matches) return;

    release();
    nslots_active_ = want_nslots;
    slots_.resize(static_cast<size_t>(want_nslots));
    for (int s = 0; s < want_nslots; ++s) {
      const int need_maxfct = keep_factors ? ((nfreq - 1 - s) / want_nslots + 1) : 1;
      slots_[static_cast<size_t>(s)].maxfct = need_maxfct;
    }
  }

  int num_slots() const override { return nslots_active_; }

  int slot_idx(int f) const override {
    return (nslots_active_ > 1) ? (f % nslots_active_) : 0;
  }

  int total_factors() const override {
    int tot = 0;
    for (const auto& s : slots_) tot += s.maxfct;
    return tot;
  }

  bool any_ready() const override {
    for (const auto& s : slots_) {
      if (s.ready) return true;
    }
    return false;
  }

  int factor_and_solve(int f, bool keep_factors,
                       const double* aval_upper,
                       const double* rhs, double* sol,
                       double* out_p11_s, double* out_p23_s) override {
    const int mnum = mnum_for(f, keep_factors);
    PardisoSlot& sl = slots_[static_cast<size_t>(slot_idx(f))];
    double* av = const_cast<double*>(aval_upper);
    double* b = const_cast<double*>(rhs);
    if (!sl.ready) {
      const double t0 = out_p11_s ? clock_now_s() : 0.0;
      sl.init_iparm(opt_iparm1_, opt_iparm7_, opt_iparm20_);
      if (sl.call(11, 1, n_, ia_.data(), ja_.data(), av, b, sol) != 0) return 2;
      sl.ready = true;
      if (out_p11_s) *out_p11_s += (clock_now_s() - t0);
    }
    const double t1 = out_p23_s ? clock_now_s() : 0.0;
    if (sl.call(23, mnum, n_, ia_.data(), ja_.data(), av, b, sol) != 0) return 3;
    if (out_p23_s) *out_p23_s += (clock_now_s() - t1);
    return 0;
  }

  int solve_back(int f, const double* aval_upper,
                 const double* rhs, double* sol) override {
    const int mnum = mnum_for(f, true);
    PardisoSlot& sl = slots_[static_cast<size_t>(slot_idx(f))];
    if (!sl.ready) return 1;
    return sl.call(33, mnum, n_, ia_.data(), ja_.data(),
                   const_cast<double*>(aval_upper),
                   const_cast<double*>(rhs), sol);
  }

  void release() override {
    for (auto& s : slots_) s.release(n_, ia_.data(), ja_.data());
    slots_.clear();
    nslots_active_ = 0;
  }

 private:
  int mnum_for(int f, bool keep_factors) const {
    if (!keep_factors) return 1;
    return (nslots_active_ > 1) ? ((f / nslots_active_) + 1) : (f + 1);
  }

  int opt_iparm1_ = 2;
  int opt_iparm7_ = 0;
  int opt_iparm20_ = 1;
  int n_ = 0;
  int nnz_u_ = 0;
  std::vector<int> ia_;
  std::vector<int> ja_;
  std::vector<PardisoSlot> slots_;
  int nslots_active_ = 0;
};
#endif  // PSMT2D_HAS_PARDISO

// ============================================================================
// 2. SuiteSparse UMFPACK backend (native cross-platform complex LU, thread-safe)
// ============================================================================
#ifdef PSMT2D_HAS_UMFPACK
class UmfpackBackend final : public ISparseSolverBackend {
 public:
  UmfpackBackend() {
    umfpack_zi_defaults(control_);
    // MT2D stiffness matrices are structurally and numerically complex symmetric;
    // AMD ordering with symmetric strategy maximizes L1/L2 frontal cache locality.
    control_[UMFPACK_STRATEGY] = UMFPACK_STRATEGY_SYMMETRIC;
    std::memcpy(back_control_, control_, sizeof(control_));
    back_control_[UMFPACK_IRSTEP] = 0;
  }
  ~UmfpackBackend() override { release_all(); }

  const char* name() const override { return "umfpack"; }
  bool supports_concurrent_slots() const override { return true; }
  bool needs_aval_for_backsolve() const override { return false; }

  void set_pattern(int n, const std::vector<int>& row_ptr0,
                   const std::vector<int>& col_idx0) override {
    release_all();
    n_ = n;
    // Expand 0-based upper-triangular CSR into full symmetric 0-based CSC (CSC == CSR since A^T = A).
    std::vector<int> counts(static_cast<size_t>(n), 0);
    for (int r = 0; r < n; ++r) {
      for (int p = row_ptr0[r]; p < row_ptr0[r + 1]; ++p) {
        const int c = col_idx0[p];
        ++counts[static_cast<size_t>(r)];
        if (c != r) ++counts[static_cast<size_t>(c)];
      }
    }
    ap_.assign(static_cast<size_t>(n + 1), 0);
    for (int r = 0; r < n; ++r) ap_[static_cast<size_t>(r + 1)] = ap_[static_cast<size_t>(r)] + counts[static_cast<size_t>(r)];
    const int nnz_full = ap_[static_cast<size_t>(n)];
    ai_.assign(static_cast<size_t>(nnz_full), 0);
    full_to_upper_.assign(static_cast<size_t>(nnz_full), 0);
    std::vector<int> cursor(ap_.begin(), ap_.begin() + n);
    // Insert lower-triangle mirrors first (c > r => row r inserted into col c in ascending r order)
    // and upper-triangle entries in sorted c order => every column is strictly sorted.
    for (int r = 0; r < n; ++r) {
      for (int p = row_ptr0[r]; p < row_ptr0[r + 1]; ++p) {
        const int c = col_idx0[p];
        const int pos_rc = cursor[static_cast<size_t>(r)]++;
        ai_[static_cast<size_t>(pos_rc)] = c;
        full_to_upper_[static_cast<size_t>(pos_rc)] = p;
        if (c != r) {
          const int pos_cr = cursor[static_cast<size_t>(c)]++;
          ai_[static_cast<size_t>(pos_cr)] = r;
          full_to_upper_[static_cast<size_t>(pos_cr)] = p;
        }
      }
    }
  }

  void configure(int nfreq, bool keep_factors, int nworkers) override {
    const int want_nslots = (nworkers > 1 && nfreq > 1) ? std::min(nfreq, nworkers) : 1;
    const int want_nfac = keep_factors ? nfreq : want_nslots;
    if (nslots_active_ == want_nslots && static_cast<int>(numerics_.size()) == want_nfac &&
        keep_factors_ == keep_factors) {
      return;
    }
    release_numerics();
    nslots_active_ = want_nslots;
    keep_factors_ = keep_factors;
    numerics_.assign(static_cast<size_t>(want_nfac), nullptr);
  }

  int num_slots() const override { return nslots_active_; }

  int slot_idx(int f) const override {
    return (nslots_active_ > 1) ? (f % nslots_active_) : 0;
  }

  int total_factors() const override {
    return static_cast<int>(numerics_.size());
  }

  bool any_ready() const override {
    for (void* num : numerics_) {
      if (num != nullptr) return true;
    }
    return false;
  }

  int factor_and_solve(int f, bool keep_factors,
                       const double* aval_upper,
                       const double* rhs, double* sol,
                       double* out_p11_s, double* out_p23_s) override {
    if (!ensure_symbolic(out_p11_s)) return 2;

    const double t0 = out_p23_s ? clock_now_s() : 0.0;
    const size_t nnz_full = full_to_upper_.size();
    thread_local std::vector<double> ax, az, bx, bz, xx, xz;
    if (ax.size() < nnz_full) {
      ax.resize(nnz_full);
      az.resize(nnz_full);
    }
    for (size_t k = 0; k < nnz_full; ++k) {
      const int u = full_to_upper_[k];
      ax[k] = aval_upper[2 * u];
      az[k] = aval_upper[2 * u + 1];
    }

    const int fid = factor_index(f, keep_factors);
    if (numerics_[static_cast<size_t>(fid)] != nullptr) {
      umfpack_zi_free_numeric(&numerics_[static_cast<size_t>(fid)]);
    }
    int status = umfpack_zi_numeric(ap_.data(), ai_.data(), ax.data(), az.data(),
                                    symbolic_, &numerics_[static_cast<size_t>(fid)],
                                    control_, nullptr);
    if (status != UMFPACK_OK) return 3;

    if (bx.size() < static_cast<size_t>(n_)) {
      bx.resize(static_cast<size_t>(n_));
      bz.resize(static_cast<size_t>(n_));
      xx.resize(static_cast<size_t>(n_));
      xz.resize(static_cast<size_t>(n_));
    }
    for (int i = 0; i < n_; ++i) {
      bx[static_cast<size_t>(i)] = rhs[2 * i];
      bz[static_cast<size_t>(i)] = rhs[2 * i + 1];
    }
    status = umfpack_zi_solve(UMFPACK_A, ap_.data(), ai_.data(), ax.data(), az.data(),
                              xx.data(), xz.data(), bx.data(), bz.data(),
                              numerics_[static_cast<size_t>(fid)], control_, nullptr);
    if (!keep_factors && numerics_[static_cast<size_t>(fid)] != nullptr) {
      umfpack_zi_free_numeric(&numerics_[static_cast<size_t>(fid)]);
    }
    if (status != UMFPACK_OK) return 3;
    for (int i = 0; i < n_; ++i) {
      sol[2 * i] = xx[static_cast<size_t>(i)];
      sol[2 * i + 1] = xz[static_cast<size_t>(i)];
    }
    if (out_p23_s) *out_p23_s += (clock_now_s() - t0);
    return 0;
  }

  int solve_back(int f, const double* /*aval_upper*/,
                 const double* rhs, double* sol) override {
    const int fid = factor_index(f, true);
    if (fid < 0 || fid >= static_cast<int>(numerics_.size()) ||
        numerics_[static_cast<size_t>(fid)] == nullptr) {
      return 1;
    }
    thread_local std::vector<double> bx, bz, xx, xz;
    if (bx.size() < static_cast<size_t>(n_)) {
      bx.resize(static_cast<size_t>(n_));
      bz.resize(static_cast<size_t>(n_));
      xx.resize(static_cast<size_t>(n_));
      xz.resize(static_cast<size_t>(n_));
    }
    for (int i = 0; i < n_; ++i) {
      bx[static_cast<size_t>(i)] = rhs[2 * i];
      bz[static_cast<size_t>(i)] = rhs[2 * i + 1];
    }
    // UMFPACK_IRSTEP == 0 performs pure triangular LU solve without touching Ax/Az.
    const int status = umfpack_zi_solve(UMFPACK_A, nullptr, nullptr, nullptr, nullptr,
                                        xx.data(), xz.data(), bx.data(), bz.data(),
                                        numerics_[static_cast<size_t>(fid)], back_control_, nullptr);
    if (status != UMFPACK_OK) return 1;
    for (int i = 0; i < n_; ++i) {
      sol[2 * i] = xx[static_cast<size_t>(i)];
      sol[2 * i + 1] = xz[static_cast<size_t>(i)];
    }
    return 0;
  }

  void release() override { release_all(); }

 private:
  int factor_index(int f, bool keep_factors) const {
    return keep_factors ? f : slot_idx(f);
  }

  bool ensure_symbolic(double* out_p11_s) {
    if (symbolic_ != nullptr) return true;
    std::lock_guard<std::mutex> lk(sym_mtx_);
    if (symbolic_ != nullptr) return true;
    const double t0 = out_p11_s ? clock_now_s() : 0.0;
    const int status = umfpack_zi_symbolic(n_, n_, ap_.data(), ai_.data(),
                                           nullptr, nullptr, &symbolic_, control_, nullptr);
    if (out_p11_s) *out_p11_s += (clock_now_s() - t0);
    return status == UMFPACK_OK && symbolic_ != nullptr;
  }

  void release_numerics() {
    for (void*& num : numerics_) {
      if (num != nullptr) umfpack_zi_free_numeric(&num);
    }
    numerics_.clear();
  }

  void release_all() {
    release_numerics();
    if (symbolic_ != nullptr) umfpack_zi_free_symbolic(&symbolic_);
    nslots_active_ = 0;
  }

  int n_ = 0;
  std::vector<int> ap_;
  std::vector<int> ai_;
  std::vector<int> full_to_upper_;
  double control_[UMFPACK_CONTROL];
  double back_control_[UMFPACK_CONTROL];
  std::mutex sym_mtx_;
  void* symbolic_ = nullptr;
  std::vector<void*> numerics_;
  int nslots_active_ = 0;
  bool keep_factors_ = false;
};
#endif  // PSMT2D_HAS_UMFPACK

// ============================================================================
// 3. MUMPS ZMUMPS backend (native open-source complex symmetric LDL^T, SYM=2)
// ============================================================================
#ifdef PSMT2D_HAS_MUMPS
class MumpsBackend final : public ISparseSolverBackend {
 public:
  MumpsBackend() = default;
  ~MumpsBackend() override { release(); }

  const char* name() const override { return "mumps"; }
  bool supports_concurrent_slots() const override { return false; }

  void set_pattern(int n, const std::vector<int>& row_ptr0,
                   const std::vector<int>& col_idx0) override {
    release();
    n_ = n;
    nnz_u_ = static_cast<int>(col_idx0.size());
    irn_.resize(static_cast<size_t>(nnz_u_));
    jcn_.resize(static_cast<size_t>(nnz_u_));
    for (int r = 0; r < n; ++r) {
      for (int p = row_ptr0[r]; p < row_ptr0[r + 1]; ++p) {
        irn_[static_cast<size_t>(p)] = r + 1;
        jcn_[static_cast<size_t>(p)] = col_idx0[p] + 1;
      }
    }
  }

  void configure(int nfreq, bool keep_factors, int /*nworkers*/) override {
    const int want_nfac = keep_factors ? nfreq : 1;
    keep_factors_ = keep_factors;
    if (static_cast<int>(instances_.size()) < want_nfac) {
      instances_.resize(static_cast<size_t>(want_nfac));
    }
  }

  int num_slots() const override { return 1; }
  int slot_idx(int /*f*/) const override { return 0; }
  int total_factors() const override { return static_cast<int>(instances_.size()); }

  bool any_ready() const override {
    for (const auto& inst : instances_) {
      if (inst.analyzed) return true;
    }
    return false;
  }

  static std::mutex& global_mutex() {
    // Intentionally leaked to avoid static destruction order issues at process exit.
    static std::mutex* mtx = new std::mutex();
    return *mtx;
  }

  int factor_and_solve(int f, bool keep_factors,
                       const double* aval_upper,
                       const double* rhs, double* sol,
                       double* out_p11_s, double* out_p23_s) override {
    std::lock_guard<std::mutex> lk(global_mutex());
    const int fid = keep_factors ? f : 0;
    Instance& inst = instances_[static_cast<size_t>(fid)];
    if (!inst.initialized) {
      std::memset(&inst.id, 0, sizeof(ZMUMPS_STRUC_C));
      inst.id.comm_fortran = -987654;  // USE_COMM_WORLD
      inst.id.par = 1;
      inst.id.sym = 2;  // General complex symmetric
      inst.id.job = -1;
      zmumps_c(&inst.id);
      if (inst.id.infog[0] < 0) return 2;
      inst.id.icntl[0] = -1;
      inst.id.icntl[1] = -1;
      inst.id.icntl[2] = -1;
      inst.id.icntl[3] = 0;
      inst.id.icntl[13] = 30; // 30% workspace relaxation
      inst.initialized = true;
    }
    inst.id.n = n_;
    inst.id.nnz = static_cast<MUMPS_INT8>(nnz_u_);
    inst.id.irn = irn_.data();
    inst.id.jcn = jcn_.data();
    inst.id.a = reinterpret_cast<ZMUMPS_COMPLEX*>(const_cast<double*>(aval_upper));

    if (!inst.analyzed) {
      const double t0 = out_p11_s ? clock_now_s() : 0.0;
      if (!cached_perm_.empty()) {
        // Reuse METIS ordering computed once for this mesh pattern.
        inst.id.icntl[6] = 1;
        inst.id.perm_in = cached_perm_.data();
      } else {
        inst.id.icntl[6] = 5;  // METIS
      }
      inst.id.job = 1;
      zmumps_c(&inst.id);
      if (out_p11_s) *out_p11_s += (clock_now_s() - t0);
      if (inst.id.infog[0] < 0) return 2;
      if (cached_perm_.empty() && inst.id.sym_perm != nullptr) {
        cached_perm_.assign(inst.id.sym_perm, inst.id.sym_perm + n_);
      }
      inst.analyzed = true;
    }

    const double t1 = out_p23_s ? clock_now_s() : 0.0;
    std::memcpy(sol, rhs, static_cast<size_t>(n_) * 2 * sizeof(double));
    inst.id.rhs = reinterpret_cast<ZMUMPS_COMPLEX*>(sol);
    inst.id.nrhs = 1;
    inst.id.lrhs = n_;
    inst.id.job = 5;  // Factorize + solve (equivalent to job=2 then job=3)
    zmumps_c(&inst.id);
    if (out_p23_s) *out_p23_s += (clock_now_s() - t1);
    if (inst.id.infog[0] < 0) return 3;
    return 0;
  }

  int solve_back(int f, const double* aval_upper,
                 const double* rhs, double* sol) override {
    std::lock_guard<std::mutex> lk(global_mutex());
    if (f < 0 || f >= static_cast<int>(instances_.size())) return 1;
    Instance& inst = instances_[static_cast<size_t>(f)];
    if (!inst.analyzed) return 1;
    std::memcpy(sol, rhs, static_cast<size_t>(n_) * 2 * sizeof(double));
    inst.id.a = reinterpret_cast<ZMUMPS_COMPLEX*>(const_cast<double*>(aval_upper));
    inst.id.rhs = reinterpret_cast<ZMUMPS_COMPLEX*>(sol);
    inst.id.nrhs = 1;
    inst.id.lrhs = n_;
    inst.id.job = 3;
    zmumps_c(&inst.id);
    return (inst.id.infog[0] < 0) ? 1 : 0;
  }

  void release() override {
    std::lock_guard<std::mutex> lk(global_mutex());
    for (auto& inst : instances_) {
      if (inst.initialized) {
        inst.id.job = -2;
        zmumps_c(&inst.id);
        inst.initialized = false;
        inst.analyzed = false;
      }
    }
    instances_.clear();
    cached_perm_.clear();
  }

 private:
  struct Instance {
    ZMUMPS_STRUC_C id;
    bool initialized = false;
    bool analyzed = false;
  };

  int n_ = 0;
  int nnz_u_ = 0;
  std::vector<int> irn_;
  std::vector<int> jcn_;
  std::vector<int> cached_perm_;
  std::vector<Instance> instances_;
  bool keep_factors_ = false;
};
#endif  // PSMT2D_HAS_MUMPS

// ============================================================================
// 4. Eigen::SparseLU fallback backend (zero external dependencies)
// ============================================================================
class EigenLuBackend final : public ISparseSolverBackend {
 public:
  using CMat = Eigen::SparseMatrix<std::complex<double>, Eigen::ColMajor, int>;
  using Solver = Eigen::SparseLU<CMat, Eigen::COLAMDOrdering<int>>;

  EigenLuBackend() = default;
  ~EigenLuBackend() override { release(); }

  const char* name() const override { return "eigen"; }
  bool supports_concurrent_slots() const override { return true; }
  bool needs_aval_for_backsolve() const override { return false; }

  void set_pattern(int n, const std::vector<int>& row_ptr0,
                   const std::vector<int>& col_idx0) override {
    release();
    n_ = n;
    std::vector<int> counts(static_cast<size_t>(n), 0);
    for (int r = 0; r < n; ++r) {
      for (int p = row_ptr0[r]; p < row_ptr0[r + 1]; ++p) {
        const int c = col_idx0[p];
        ++counts[static_cast<size_t>(r)];
        if (c != r) ++counts[static_cast<size_t>(c)];
      }
    }
    ap_.assign(static_cast<size_t>(n + 1), 0);
    for (int r = 0; r < n; ++r) ap_[static_cast<size_t>(r + 1)] = ap_[static_cast<size_t>(r)] + counts[static_cast<size_t>(r)];
    const int nnz_full = ap_[static_cast<size_t>(n)];
    ai_.assign(static_cast<size_t>(nnz_full), 0);
    full_to_upper_.assign(static_cast<size_t>(nnz_full), 0);
    std::vector<int> cursor(ap_.begin(), ap_.begin() + n);
    for (int r = 0; r < n; ++r) {
      for (int p = row_ptr0[r]; p < row_ptr0[r + 1]; ++p) {
        const int c = col_idx0[p];
        const int pos_rc = cursor[static_cast<size_t>(r)]++;
        ai_[static_cast<size_t>(pos_rc)] = c;
        full_to_upper_[static_cast<size_t>(pos_rc)] = p;
        if (c != r) {
          const int pos_cr = cursor[static_cast<size_t>(c)]++;
          ai_[static_cast<size_t>(pos_cr)] = r;
          full_to_upper_[static_cast<size_t>(pos_cr)] = p;
        }
      }
    }
  }

  void configure(int nfreq, bool keep_factors, int nworkers) override {
    const int want_nslots = (nworkers > 1 && nfreq > 1) ? std::min(nfreq, nworkers) : 1;
    const int want_nfac = keep_factors ? nfreq : want_nslots;
    if (nslots_active_ == want_nslots && static_cast<int>(solvers_.size()) == want_nfac &&
        keep_factors_ == keep_factors) {
      return;
    }
    release();
    nslots_active_ = want_nslots;
    keep_factors_ = keep_factors;
    solvers_.resize(static_cast<size_t>(want_nfac));
    analyzed_.assign(static_cast<size_t>(want_nfac), 0);
  }

  int num_slots() const override { return nslots_active_; }
  int slot_idx(int f) const override { return (nslots_active_ > 1) ? (f % nslots_active_) : 0; }
  int total_factors() const override { return static_cast<int>(solvers_.size()); }

  bool any_ready() const override {
    for (unsigned char a : analyzed_) {
      if (a != 0) return true;
    }
    return false;
  }

  int factor_and_solve(int f, bool keep_factors,
                       const double* aval_upper,
                       const double* rhs, double* sol,
                       double* out_p11_s, double* out_p23_s) override {
    const int fid = keep_factors ? f : slot_idx(f);
    if (!solvers_[static_cast<size_t>(fid)]) {
      solvers_[static_cast<size_t>(fid)].reset(new Solver());
    }
    Solver& lu = *solvers_[static_cast<size_t>(fid)];

    const size_t nnz_full = full_to_upper_.size();
    thread_local std::vector<std::complex<double>> vals;
    if (vals.size() < nnz_full) vals.resize(nnz_full);
    for (size_t k = 0; k < nnz_full; ++k) {
      const int u = full_to_upper_[k];
      vals[k] = std::complex<double>(aval_upper[2 * u], aval_upper[2 * u + 1]);
    }
    Eigen::Map<const CMat> mat(n_, n_, static_cast<int>(nnz_full),
                               ap_.data(), ai_.data(), vals.data());
    if (!analyzed_[static_cast<size_t>(fid)]) {
      const double t0 = out_p11_s ? clock_now_s() : 0.0;
      lu.analyzePattern(mat);
      if (out_p11_s) *out_p11_s += (clock_now_s() - t0);
      analyzed_[static_cast<size_t>(fid)] = 1;
    }
    const double t1 = out_p23_s ? clock_now_s() : 0.0;
    lu.factorize(mat);
    if (lu.info() != Eigen::Success) return 3;
    Eigen::Map<const Eigen::VectorXcd> b(reinterpret_cast<const std::complex<double>*>(rhs), n_);
    Eigen::Map<Eigen::VectorXcd> x(reinterpret_cast<std::complex<double>*>(sol), n_);
    x = lu.solve(b);
    if (out_p23_s) *out_p23_s += (clock_now_s() - t1);
    return (lu.info() == Eigen::Success) ? 0 : 3;
  }

  int solve_back(int f, const double* /*aval_upper*/,
                 const double* rhs, double* sol) override {
    if (f < 0 || f >= static_cast<int>(solvers_.size()) || !solvers_[static_cast<size_t>(f)]) {
      return 1;
    }
    Solver& lu = *solvers_[static_cast<size_t>(f)];
    Eigen::Map<const Eigen::VectorXcd> b(reinterpret_cast<const std::complex<double>*>(rhs), n_);
    Eigen::Map<Eigen::VectorXcd> x(reinterpret_cast<std::complex<double>*>(sol), n_);
    x = lu.solve(b);
    return (lu.info() == Eigen::Success) ? 0 : 1;
  }

  void release() override {
    solvers_.clear();
    analyzed_.clear();
    nslots_active_ = 0;
  }

 private:
  int n_ = 0;
  std::vector<int> ap_;
  std::vector<int> ai_;
  std::vector<int> full_to_upper_;
  std::vector<std::unique_ptr<Solver>> solvers_;
  std::vector<unsigned char> analyzed_;
  int nslots_active_ = 0;
  bool keep_factors_ = false;
};

}  // namespace

const char* default_sparse_solver_name() {
#if defined(PSMT2D_DEFAULT_SOLVER_NAME)
  return PSMT2D_DEFAULT_SOLVER_NAME;
#elif defined(PSMT2D_HAS_PARDISO)
  return "pardiso";
#elif defined(PSMT2D_HAS_UMFPACK)
  return "umfpack";
#elif defined(PSMT2D_HAS_MUMPS)
  return "mumps";
#else
  return "eigen";
#endif
}

bool sparse_solver_backend_available(const char* name) {
  if (!name || !name[0]) return false;
  if (std::strcmp(name, "auto") == 0 || std::strcmp(name, "any") == 0) return true;
#ifdef PSMT2D_HAS_PARDISO
  if (std::strcmp(name, "pardiso") == 0) return true;
#endif
#ifdef PSMT2D_HAS_MUMPS
  if (std::strcmp(name, "mumps") == 0) return true;
#endif
#ifdef PSMT2D_HAS_UMFPACK
  if (std::strcmp(name, "umfpack") == 0) return true;
#endif
  if (std::strcmp(name, "eigen") == 0) return true;
  return false;
}

std::unique_ptr<ISparseSolverBackend> create_sparse_solver_backend(
    const std::string& requested_name, int opt_iparm1, int opt_iparm7, int opt_iparm20) {
  (void)opt_iparm1;
  (void)opt_iparm7;
  (void)opt_iparm20;
  std::string choice = requested_name;
  if (choice.empty() || choice == "auto" || choice == "any") {
    choice = default_sparse_solver_name();
  }
#ifdef PSMT2D_HAS_PARDISO
  if (choice == "pardiso") {
    return std::unique_ptr<ISparseSolverBackend>(
        new PardisoBackend(opt_iparm1, opt_iparm7, opt_iparm20));
  }
#endif
#ifdef PSMT2D_HAS_MUMPS
  if (choice == "mumps") {
    return std::unique_ptr<ISparseSolverBackend>(new MumpsBackend());
  }
#endif
#ifdef PSMT2D_HAS_UMFPACK
  if (choice == "umfpack") {
    return std::unique_ptr<ISparseSolverBackend>(new UmfpackBackend());
  }
#endif
  if (choice == "eigen") {
    return std::unique_ptr<ISparseSolverBackend>(new EigenLuBackend());
  }
  // Fall back to default compiled backend if an unavailable name was passed.
  const std::string fallback = default_sparse_solver_name();
  if (fallback != choice) {
    return create_sparse_solver_backend(fallback, opt_iparm1, opt_iparm7, opt_iparm20);
  }
  return std::unique_ptr<ISparseSolverBackend>(new EigenLuBackend());
}

void sparse_solver_worker_thread_init() {
#ifdef PSMT2D_HAS_PARDISO
  MKL_Set_Num_Threads_Local(1);
#endif
}

void SparseSolverBank::ensure_backend(const std::string& requested_name,
                                      int opt_iparm1, int opt_iparm7, int opt_iparm20) {
  std::string target = requested_name;
  if (target.empty() || target == "auto" || target == "any") {
    target = default_sparse_solver_name();
  }
  if (backend && std::strcmp(backend->name(), target.c_str()) == 0) return;
  if (backend) backend->release();
  backend = create_sparse_solver_backend(target, opt_iparm1, opt_iparm7, opt_iparm20);
  pattern_bound = false;
}

}  // namespace psmt2d
