// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#ifndef PSMT2D_SPARSE_SOLVER_HPP
#define PSMT2D_SPARSE_SOLVER_HPP

#include <memory>
#include <string>
#include <vector>

namespace psmt2d {

// Abstract backend interface for complex-symmetric sparse linear systems A * x = b
// stored as 0-based upper-triangular CSR with interleaved complex double values.
class ISparseSolverBackend {
 public:
  virtual ~ISparseSolverBackend() = default;

  virtual const char* name() const = 0;

  // True when independent frequency slots may safely factorize/solve concurrently
  // on separate C++ threads.
  virtual bool supports_concurrent_slots() const = 0;

  // True when solve_back() reads aval_upper (e.g., for iterative refinement).
  virtual bool needs_aval_for_backsolve() const { return true; }

  // Bind a 0-based upper-triangular CSR sparsity pattern (called once per mesh).
  virtual void set_pattern(int n, const std::vector<int>& row_ptr0,
                           const std::vector<int>& col_idx0) = 0;

  // Configure per-frequency factor storage and worker slot partitioning.
  virtual void configure(int nfreq, bool keep_factors, int nworkers) = 0;

  virtual int num_slots() const = 0;
  virtual int slot_idx(int f) const = 0;
  virtual int total_factors() const = 0;
  virtual bool any_ready() const = 0;

  // Factorize frequency f (interleaved upper-triangular values, length 2*nnz_u)
  // and solve A*x = b (interleaved complex vectors, length 2*n). Returns 0 on success.
  virtual int factor_and_solve(int f, bool keep_factors,
                               const double* aval_upper,
                               const double* rhs, double* sol,
                               double* out_p11_s, double* out_p23_s) = 0;

  // Back-substitute using the retained factorization for frequency f. Returns 0 on success.
  virtual int solve_back(int f, const double* aval_upper,
                         const double* rhs, double* sol) = 0;

  virtual void release() = 0;
};

// Per-mode (TE or TM) sparse linear system container combining mesh DOF maps,
// canonical 0-based upper-triangular CSR sparsity, and a pluggable solver backend.
struct SparseSolverBank {
  int n = 0;
  std::vector<int> row_ptr;      // 0-based CSR row pointers (size n + 1)
  std::vector<int> col_idx;      // 0-based upper-triangular CSR column indices
  int nnz_u = 0;

  std::vector<int> full_to_red;  // Global DOF -> reduced unknown index (-1 if Dirichlet)
  std::vector<int> red_to_full;  // Reduced unknown index -> global DOF

  std::unique_ptr<ISparseSolverBackend> backend;
  bool pattern_bound = false;

  void ensure_backend(const std::string& requested_name,
                      int opt_iparm1, int opt_iparm7, int opt_iparm20);

  void bind_pattern() {
    if (backend && n > 0 && !pattern_bound) {
      backend->set_pattern(n, row_ptr, col_idx);
      pattern_bound = true;
    }
  }

  const char* backend_name() const {
    return backend ? backend->name() : "none";
  }

  bool supports_concurrent_slots() const {
    return backend ? backend->supports_concurrent_slots() : false;
  }

  bool needs_aval_for_backsolve() const {
    return backend ? backend->needs_aval_for_backsolve() : true;
  }

  bool any_ready() const {
    return backend ? backend->any_ready() : false;
  }

  int num_slots() const {
    return backend ? backend->num_slots() : 0;
  }

  int slot_idx(int f) const {
    return backend ? backend->slot_idx(f) : 0;
  }

  int total_factors() const {
    return backend ? backend->total_factors() : 0;
  }

  void configure_slots(int nfreq, bool keep_factors, int nworkers) {
    if (!backend) return;
    bind_pattern();
    backend->configure(nfreq, keep_factors, nworkers);
  }

  int factor_and_solve(int f, bool keep_factors,
                       const double* aval_upper,
                       const double* rhs, double* sol,
                       double* out_p11_s, double* out_p23_s) {
    if (!backend) return 1;
    return backend->factor_and_solve(f, keep_factors, aval_upper, rhs, sol, out_p11_s, out_p23_s);
  }

  int solve_back(int f, const double* aval_upper,
                 const double* rhs, double* sol) {
    if (!backend) return 1;
    return backend->solve_back(f, aval_upper, rhs, sol);
  }

  void release() {
    if (backend) backend->release();
    pattern_bound = false;
  }
};

// Backend registry and per-thread initialization helpers (defined in sparse_solver_backends.cpp).
bool sparse_solver_backend_available(const char* name);
const char* default_sparse_solver_name();
std::unique_ptr<ISparseSolverBackend> create_sparse_solver_backend(
    const std::string& requested_name, int opt_iparm1, int opt_iparm7, int opt_iparm20);
void sparse_solver_worker_thread_init();

}  // namespace psmt2d

#endif  // PSMT2D_SPARSE_SOLVER_HPP
